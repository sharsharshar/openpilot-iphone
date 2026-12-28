// Phone end of the car link (link/PROTOCOL.md). The protocol logic is the C in link/ (opl_client.h), which arrives through the
// bridging header; this file owns the socket, the timer, the key and the state the UI shows.
import Foundation
#if canImport(Combine)
import Combine
#else
// Linux test builds only.
protocol ObservableObject: AnyObject {}
@propertyWrapper struct Published<Value> { var wrappedValue: Value }
#endif
#if canImport(Security)
import Security
#endif
#if canImport(Glibc)
import Glibc
#endif

struct CarLinkConfig {
    /// The bridge's address. A numeric address keeps name lookup off the link queue.
    var host: String
    var port: UInt16 = UInt16(OPL_UDP_PORT)
    /// nil: the system routes by address. A name from CarLink.interfaces() pins the socket to it (Wi-Fi or USB Ethernet).
    var interface: String? = nil
    var heartbeatPeriod: TimeInterval = 0.05
    /// Heartbeats stop this long after the last confirmAlive. The bridge drops controls at most 0.3 s after the last one.
    var aliveMaxAge: TimeInterval = 0.15
    var pingPeriod: TimeInterval = 0.1
    var linkTimeout: TimeInterval = 1.0
}

enum CarLinkState: String {
    case stopped, connecting, connected
    /// The bridge speaks another protocol version. Nothing can be sent to it until one side is updated.
    case versionMismatch = "bridge firmware and app do not match"
}

struct CarLinkStatus {
    var state: CarLinkState = .stopped
    /// From WELCOME: the bridge firmware was built with car safety modes locked out.
    var bridgeLocked = true
    var canBusCount = 0
    /// False while the pipeline has not been confirmed recently, so no heartbeats are going out.
    var heartbeatActive = false
    var rttMedianMs = 0.0
    var rttP99Ms = 0.0
    var rttMaxMs = 0.0
    var pings: UInt32 = 0
    var pongs: UInt32 = 0
    var dropped: UInt32 = 0
    var sessions: UInt32 = 0
    /// Also carries the version mismatch text, so that a view that shows errors shows it.
    var socketError: String? = nil
}

/// The pre-shared key. There is no default. To install one, put a file named opl.key (64 hex digits, or 32 raw bytes) in the
/// app's Documents folder; it is copied to the Keychain, after which the file can be deleted.
enum CarLinkKey {
    static let fileName = "opl.key"

    static func load() -> [UInt8]? {
        if let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first,
           let data = try? Data(contentsOf: docs.appendingPathComponent(fileName)),
           let key = parse([UInt8](data)) {
            save(key)
            return key
        }
        return fromKeychain()
    }

    static func parse(_ bytes: [UInt8]) -> [UInt8]? {
        var key = [UInt8](repeating: 0, count: Int(OPL_KEY_LEN))
        return opl_key_parse(bytes, bytes.count, &key) ? key : nil
    }

#if canImport(Security)
    private static var query: [String: Any] {
        [kSecClass as String: kSecClassGenericPassword,
         kSecAttrService as String: "openpilot-phone.car-link",
         kSecAttrAccount as String: "psk"]
    }

    static func save(_ key: [UInt8]) {
        SecItemDelete(query as CFDictionary)
        var item = query
        item[kSecValueData as String] = Data(key)
        item[kSecAttrAccessible as String] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
        SecItemAdd(item as CFDictionary, nil)
    }

    static func fromKeychain() -> [UInt8]? {
        var q = query
        q[kSecReturnData as String] = true
        var out: CFTypeRef?
        guard SecItemCopyMatching(q as CFDictionary, &out) == errSecSuccess, let data = out as? Data,
              data.count == Int(OPL_KEY_LEN) else { return nil }
        return [UInt8](data)
    }
#else
    static func save(_ key: [UInt8]) {}
    static func fromKeychain() -> [UInt8]? { nil }
#endif
}

/// UDP client for the bridge. BSD sockets rather than Network.framework: the same code then runs in the Linux test against a
/// simulated bridge, and pinning to one interface (Wi-Fi or USB Ethernet) is a single socket option.
///
/// All socket and protocol work happens on one private high-priority queue with its own timer. A hung pipeline does not stop
/// that timer, which is why heartbeats depend on confirmAlive instead. Published properties and callbacks are on the main queue.
final class CarLink: ObservableObject {
    @Published private(set) var status = CarLinkStatus()
    @Published private(set) var health: opl_health_t? = nil
    @Published private(set) var carState: opl_car_state_t? = nil

    var onHealth: ((opl_health_t) -> Void)?
    var onCarState: ((opl_car_state_t) -> Void)?

    private let queue = DispatchQueue(label: "carlink", qos: .userInteractive)

    // Touched only on `queue`:
    private var client: OpaquePointer?
    private var clientMemory: UnsafeMutableRawPointer?
    private var config: CarLinkConfig?
    private var timer: DispatchSourceTimer?
    private var reader: DispatchSourceRead?
    private var fd: Int32 = -1
    private var socketOpenedAt: UInt64 = 0
    private var socketError: String?
    private var welcome = opl_welcome_t()
    private var lastAlive: UInt64 = 0
    private var lastPublish: UInt64 = 0
    private var publishedState = CarLinkState.stopped

    /// Microseconds on a clock that keeps counting while the device sleeps and that time adjustments do not touch: the
    /// bridge relies on this clock being at most 976 ppm fast (link/PROTOCOL.md, "Message age").
    static func nowMicros() -> UInt64 {
        var t = timespec()
        clock_gettime(CLOCK_MONOTONIC_RAW, &t)
        return UInt64(t.tv_sec) * 1_000_000 + UInt64(t.tv_nsec) / 1000
    }

    deinit {
        // No queue.sync: the last reference can be dropped on `queue` itself. Nothing else can be using self here.
        teardown()
    }

    // MARK: control (any thread)

    func start(_ config: CarLinkConfig, key: [UInt8]) {
        precondition(key.count == Int(OPL_KEY_LEN))
        queue.async { [self] in
            self.teardown()
            self.config = config
            var c = opl_client_default_config()
            c.heartbeat_period_us = UInt32(config.heartbeatPeriod * 1e6)
            c.alive_max_age_us = UInt32(config.aliveMaxAge * 1e6)
            c.ping_period_us = UInt32(config.pingPeriod * 1e6)
            c.link_timeout_us = UInt32(config.linkTimeout * 1e6)
            let memory = UnsafeMutableRawPointer.allocate(byteCount: opl_client_size(), alignment: 16)
            let client = OpaquePointer(memory)
            opl_client_init(client, &c, key)
            self.clientMemory = memory
            self.client = client
            opl_client_start(client, CarLink.nowMicros(), UInt32.random(in: .min ... .max))
            self.openSocket()
            let timer = DispatchSource.makeTimerSource(flags: .strict, queue: self.queue)
            timer.schedule(deadline: .now(), repeating: .milliseconds(5), leeway: .milliseconds(1))
            timer.setEventHandler { [weak self] in self?.tick() }
            self.timer = timer
            timer.resume()
        }
    }

    func stop() {
        queue.async {
            self.teardown()
            self.publish(CarLink.nowMicros())
        }
    }

    /// Call each time the camera-to-model pipeline completes a good step. Without it no heartbeat is sent.
    /// `engaged` is what the heartbeat tells the gate.
    func confirmAlive(engaged: Bool) {
        let at = CarLink.nowMicros()  // taken here, so that a backed-up queue cannot make an old step look new
        queue.async {
            guard let client = self.client else { return }
            self.lastAlive = at
            opl_client_alive(client, at, engaged)
        }
    }

    /// One MODEL_CMD per model step. `capturedAtMicros` is the camera frame's time on the nowMicros() clock.
    /// Non-finite values are sent as zeros with valid = false. Dropped silently while not connected.
    func sendModelCommand(frameID: UInt32, curvature: Float, accel: Float, vEgo: Float, shouldStop: Bool, valid: Bool,
                          capturedAtMicros: UInt64) {
        queue.async {
            let now = CarLink.nowMicros()
            var cmd = opl_model_cmd_t()
            cmd.frame_id = frameID
            if curvature.isFinite && accel.isFinite && vEgo.isFinite {
                cmd.desired_curvature = curvature
                cmd.desired_accel = accel
                cmd.v_ego_used = vEgo
                cmd.valid = valid ? 1 : 0
            }
            cmd.should_stop = shouldStop ? 1 : 0
            let ageMs = now > capturedAtMicros ? (now - capturedAtMicros) / 1000 : 0
            cmd.age_ms = UInt16(min(ageMs, UInt64(UInt16.max)))
            self.sendBuilt { client, out, cap in opl_client_model_cmd(client, now, &cmd, out, cap) }
        }
    }

    /// Never sent automatically. After a reconnect the bridge is SILENT again until this is called.
    func setSafetyMode(_ mode: UInt16, param: UInt16, alternativeExperience: UInt16 = 0) {
        queue.async {
            var s = opl_set_safety_t(mode: mode, param: param, alternative_experience: alternativeExperience)
            self.sendBuilt { client, out, cap in opl_client_set_safety(client, CarLink.nowMicros(), &s, out, cap) }
        }
    }

    /// Network interfaces that are up and have an address, for the UI. On an iPhone en0 is Wi-Fi; a USB Ethernet bridge
    /// shows up as another en name.
    static func interfaces() -> [String] {
        var list: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&list) == 0 else { return [] }
        defer { freeifaddrs(list) }
        var names: [String] = []
        var p = list
        while let cur = p {
            p = cur.pointee.ifa_next
            guard let addr = cur.pointee.ifa_addr, (Int32(cur.pointee.ifa_flags) & Int32(IFF_UP)) != 0,
                  Int32(addr.pointee.sa_family) == AF_INET || Int32(addr.pointee.sa_family) == AF_INET6 else { continue }
            let name = String(cString: cur.pointee.ifa_name)
            if !names.contains(name) { names.append(name) }
        }
        return names
    }

    // MARK: on `queue`

    private func teardown() {
        timer?.cancel()
        timer = nil
        closeSocket()
        if let client = client { opl_client_stop(client) }
        client = nil
        clientMemory?.deallocate()
        clientMemory = nil
        lastAlive = 0
        socketError = nil
    }

    private func closeSocket() {
        if let reader = reader {
            reader.cancel()  // its cancel handler closes the descriptor
        } else if fd >= 0 {
            close(fd)
        }
        reader = nil
        fd = -1
    }

    private func fail(_ what: String) {
        socketError = "\(what): \(String(cString: strerror(errno)))"
    }

    /// Failures are retried from tick(): the USB Ethernet interface may appear after the app starts.
    private func openSocket() {
        closeSocket()
        socketOpenedAt = CarLink.nowMicros()
        guard let config = config else { return }
        var hints = addrinfo()
#if canImport(Glibc)
        hints.ai_socktype = Int32(SOCK_DGRAM.rawValue)
#else
        hints.ai_socktype = SOCK_DGRAM
#endif
        var found: UnsafeMutablePointer<addrinfo>?
        let rc = getaddrinfo(config.host, String(config.port), &hints, &found)
        guard rc == 0, let ai = found else {
            socketError = "\(config.host): \(String(cString: gai_strerror(rc)))"
            return
        }
        defer { freeaddrinfo(found) }
        let s = socket(ai.pointee.ai_family, ai.pointee.ai_socktype, 0)
        if s < 0 {
            fail("socket")
            return
        }
        if let name = config.interface, !bind(socket: s, family: ai.pointee.ai_family, to: name) {
            fail("interface \(name)")
            close(s)
            return
        }
        if connect(s, ai.pointee.ai_addr, ai.pointee.ai_addrlen) != 0 || fcntl(s, F_SETFL, O_NONBLOCK) != 0 {
            fail("connect")
            close(s)
            return
        }
        fd = s
        socketError = nil
        let reader = DispatchSource.makeReadSource(fileDescriptor: s, queue: queue)
        reader.setEventHandler { [weak self] in self?.receive() }
        reader.setCancelHandler { close(s) }
        self.reader = reader
        reader.resume()
    }

    private func bind(socket s: Int32, family: Int32, to name: String) -> Bool {
#if canImport(Darwin)
        var index = if_nametoindex(name)
        if index == 0 { return false }
        let v6 = family == AF_INET6
        return setsockopt(s, v6 ? Int32(IPPROTO_IPV6) : Int32(IPPROTO_IP), v6 ? IPV6_BOUND_IF : IP_BOUND_IF,
                          &index, socklen_t(MemoryLayout.size(ofValue: index))) == 0
#else
        return setsockopt(s, SOL_SOCKET, SO_BINDTODEVICE, name, socklen_t(name.utf8.count)) == 0
#endif
    }

    private func transmit(_ buffer: [UInt8], _ length: Int) {
        if fd < 0 { return }
        // A failed send is a lost datagram. On iOS a denied Local Network permission shows up here as "No route to host".
        if send(fd, buffer, length, 0) < 0 { fail("send") } else { socketError = nil }
    }

    private func sendBuilt(_ build: (OpaquePointer, UnsafeMutablePointer<UInt8>, Int) -> Int) {
        guard let client = client else { return }
        var out = [UInt8](repeating: 0, count: Int(OPL_MAX_DATAGRAM))
        let n = out.withUnsafeMutableBufferPointer { build(client, $0.baseAddress!, $0.count) }
        if n > 0 { transmit(out, n) }
    }

    private func tick() {
        guard let client = client else { return }
        let now = CarLink.nowMicros()
        if opl_client_state(client) != OPL_CLIENT_CONNECTED && now - socketOpenedAt > 2_000_000 {
            openSocket()
        }
        var out = [UInt8](repeating: 0, count: Int(OPL_MAX_DATAGRAM))
        while true {
            let n = out.withUnsafeMutableBufferPointer { opl_client_poll(client, now, $0.baseAddress, $0.count) }
            if n == 0 { break }
            transmit(out, n)
        }
        if stateNow() != publishedState || now - lastPublish >= 100_000 { publish(now) }
    }

    private func receive() {
        guard let client = client, fd >= 0 else { return }
        var buf = [UInt8](repeating: 0, count: Int(OPL_MAX_DATAGRAM) + 1)  // one extra: oversized datagrams stay oversized
        while true {
            let n = recv(fd, &buf, buf.count, 0)
            if n <= 0 { break }
            var ev = opl_event_t()
            opl_client_on_datagram(client, CarLink.nowMicros(), buf, n, &ev)
            if ev.kind == OPL_EV_CONNECTED {
                welcome = ev.welcome
                publish(CarLink.nowMicros())
            } else if ev.kind == OPL_EV_VERSION {
                if publishedState != .versionMismatch { publish(CarLink.nowMicros()) }
            } else if ev.kind == OPL_EV_HEALTH {
                let h = ev.health
                DispatchQueue.main.async {
                    self.health = h
                    self.onHealth?(h)
                }
            } else if ev.kind == OPL_EV_CAR_STATE {
                let c = ev.car_state
                DispatchQueue.main.async {
                    self.carState = c
                    self.onCarState?(c)
                }
            }
        }
    }

    private func stateNow() -> CarLinkState {
        guard let client = client else { return .stopped }
        switch opl_client_state(client) {
        case OPL_CLIENT_CONNECTED: return .connected
        case OPL_CLIENT_VERSION_MISMATCH: return .versionMismatch
        default: return .connecting
        }
    }

    private func publish(_ now: UInt64) {
        lastPublish = now
        publishedState = stateNow()
        var s = CarLinkStatus()
        s.state = publishedState
        s.socketError = publishedState == .versionMismatch ? CarLinkState.versionMismatch.rawValue : socketError
        if let client = client {
            var rtt = opl_rtt_stats_t()
            var counters = opl_client_counters_t()
            opl_client_rtt(client, &rtt)
            opl_client_get_counters(client, &counters)
            s.rttMedianMs = Double(rtt.median_us) / 1000
            s.rttP99Ms = Double(rtt.p99_us) / 1000
            s.rttMaxMs = Double(rtt.max_us) / 1000
            s.pings = rtt.pings
            s.pongs = rtt.pongs
            s.dropped = counters.rx_dropped
            s.sessions = counters.sessions
            if publishedState == .connected {
                s.bridgeLocked = welcome.locked != 0
                s.canBusCount = Int(welcome.can_bus_count)
                let maxAge = UInt64((config?.aliveMaxAge ?? 0) * 1e6)
                s.heartbeatActive = lastAlive != 0 && (now < lastAlive || now - lastAlive <= maxAge)
            }
        }
        let gone = publishedState != .connected
        DispatchQueue.main.async {
            self.status = s
            if gone {  // stale values must not look current
                self.health = nil
                self.carState = nil
            }
        }
    }
}
