import Foundation

// The direct Neural Engine route (experiments/ane_direct): Apple's private classes, no Core ML at run time.

struct ANEError: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

/// ios/ANEPrograms/manifest.json, written by experiments/ane_direct/make_programs.py.
struct ANEManifest: Decodable {
    struct Value: Decodable {
        let name: String
        let elements: Int
        let stride: Int
        let offset: Int
        let count: Int
    }
    struct Cut: Decodable {
        let end: Int
        let label: String
        let values: [Value]?
    }
    struct Program: Decodable {
        let name: String
        let variant: String
        let mil: String
        let recipe: String
        let weightBytes: Int
        let ops: Int
        let cuts: [Cut]
    }
    struct GoldenInput: Decodable {
        let name: String
        let offset: Int
        let count: Int
    }
    let goldenStep: Int
    let goldenDesire: Int
    let goldenInputs: [GoldenInput]?
    let programs: [Program]
}

/// Program directories (model.mil + weights/weight.bin), as ane_open wants them.
enum ANEPrograms {
    /// "coremlc" is the model.mil Core ML's own compiler wrote into the app (float32 inputs); the others are ours.
    static let names = ["dropin_io16", "A_io16", "base_io16", "coremlc"]
    static let defaultName = "dropin_io16"

    static func resource(_ file: String) throws -> URL {
        guard let dir = Bundle.main.url(forResource: "ANEPrograms", withExtension: nil) else {
            throw ANEError("ANEPrograms folder is not in the app bundle")
        }
        return dir.appendingPathComponent(file)
    }

    static func manifest() throws -> ANEManifest {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode(ANEManifest.self, from: Data(contentsOf: resource("manifest.json")))
    }

    static func workRoot() -> URL {
        let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
        return caches.appendingPathComponent("anedirect", isDirectory: true)
    }

    /// Hard link where that works, else a copy.
    static func link(_ from: URL, _ to: URL) throws {
        do {
            try FileManager.default.linkItem(at: from, to: to)
        } catch {
            try FileManager.default.copyItem(at: from, to: to)
        }
    }

    static func makeDirectory(_ url: URL) throws {
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    }

    /// The directory of a whole program, built on first use: the MIL from the bundle and the weight file assembled
    /// from the shipped model's weights (hash-checked blob by blob).
    static func directory(_ name: String) throws -> URL {
        if name == "coremlc" {
            guard let url = Bundle.main.url(forResource: "driving_supercombo", withExtension: "mlmodelc") else {
                throw ModelError.modelNotFound
            }
            return url
        }
        guard let program = try manifest().programs.first(where: { $0.name == name }) else {
            throw ANEError("no program named \(name)")
        }
        let dir = workRoot().appendingPathComponent(name, isDirectory: true)
        let weightsDir = dir.appendingPathComponent("weights", isDirectory: true)
        let mil = try Data(contentsOf: resource(program.mil))
        let recipe = try String(contentsOf: resource(program.recipe), encoding: .utf8)
        let milURL = dir.appendingPathComponent("model.mil")
        let recipeURL = dir.appendingPathComponent("recipe.txt")
        let weightURL = weightsDir.appendingPathComponent("weight.bin")
        let size = (try? FileManager.default.attributesOfItem(atPath: weightURL.path))?[.size] as? Int
        if size == program.weightBytes, (try? Data(contentsOf: milURL)) == mil,
           (try? String(contentsOf: recipeURL, encoding: .utf8)) == recipe {
            return dir
        }
        try makeDirectory(weightsDir)
        guard let baseURL = Bundle.main.url(forResource: "weight", withExtension: "bin") else {
            throw ANEError("the model's weight.bin is not in the app bundle")
        }
        let base = try Data(contentsOf: baseURL, options: .mappedIfSafe)
        let extra = try Data(contentsOf: resource("extra.bin"))
        var out: UnsafeMutablePointer<UInt8>? = nil
        var outLen = 0
        var err = [CChar](repeating: 0, count: 300)
        let ok = base.withUnsafeBytes { b -> Int32 in
            extra.withUnsafeBytes { e -> Int32 in
                ac_weights_build(recipe, b.bindMemory(to: UInt8.self).baseAddress, b.count,
                                 e.bindMemory(to: UInt8.self).baseAddress, e.count, &out, &outLen, &err, err.count)
            }
        }
        guard ok != 0, let weights = out else { throw ANEError("weights of \(name): \(String(cString: err))") }
        defer { free(weights) }
        try? FileManager.default.removeItem(at: recipeURL)
        try Data(bytesNoCopy: weights, count: outLen, deallocator: .none).write(to: weightURL, options: .atomic)
        try mil.write(to: milURL, options: .atomic)
        try recipe.write(to: recipeURL, atomically: true, encoding: .utf8)     // last: marks the directory complete
        return dir
    }

    /// Operations [0, end) of a program as their own program directory (same weight file, hard-linked).
    static func piece(of name: String, end: Int) throws -> URL {
        let whole = try directory(name)
        let text = try Data(contentsOf: whole.appendingPathComponent("model.mil"))
        var err = [CChar](repeating: 0, count: 300)
        let parsed = text.withUnsafeBytes { raw in
            ac_mil_parse(raw.bindMemory(to: CChar.self).baseAddress, raw.count, &err, err.count)
        }
        guard let mil = parsed else { throw ANEError("MIL of \(name): \(String(cString: err))") }
        defer { ac_mil_free(mil) }
        guard let cut = ac_mil_cut(mil, 0, Int32(end), &err, err.count) else {
            throw ANEError("cut: \(String(cString: err))")
        }
        defer { free(cut) }
        let dir = workRoot().appendingPathComponent("piece_\(name)_\(end)", isDirectory: true)
        try? FileManager.default.removeItem(at: dir)
        try makeDirectory(dir.appendingPathComponent("weights", isDirectory: true))
        try Data(bytes: cut, count: strlen(cut)).write(to: dir.appendingPathComponent("model.mil"))
        try link(whole.appendingPathComponent("weights/weight.bin"), dir.appendingPathComponent("weights/weight.bin"))
        return dir
    }

    /// Input and output names of a program directory, in signature order.
    static func ports(of dir: URL) throws -> (inputs: [(String, Int)], outputs: [String]) {
        let text = try Data(contentsOf: dir.appendingPathComponent("model.mil"))
        var err = [CChar](repeating: 0, count: 300)
        let parsed = text.withUnsafeBytes { raw in
            ac_mil_parse(raw.bindMemory(to: CChar.self).baseAddress, raw.count, &err, err.count)
        }
        guard let mil = parsed else { throw ANEError("MIL: \(String(cString: err))") }
        defer { ac_mil_free(mil) }
        var inputs: [(String, Int)] = []
        for i in 0..<ac_mil_num_params(mil) {
            inputs.append((String(cString: ac_mil_param_name(mil, i)), Int(ac_mil_param(mil, i)!.pointee.rank)))
        }
        var outputs: [String] = []
        for i in 0..<ac_mil_num_outputs(mil) {
            outputs.append(String(cString: ac_mil_output_name(mil, i)))
        }
        return (inputs, outputs)
    }
}

/// What ane_open and ane_chain_open say, kept for the reports.
final class ANELog {
    private(set) var lines: [String] = []
    var echo = true

    func add(_ s: String) {
        lines.append(s)
        if echo {
            print("ANE \(s)")
            NSLog("ANE %@", s)
        }
    }

    static let callback: @convention(c) (UnsafeMutableRawPointer?, UnsafePointer<CChar>?) -> Void = { ctx, line in
        guard let ctx = ctx, let line = line else { return }
        Unmanaged<ANELog>.fromOpaque(ctx).takeUnretainedValue().add(String(cString: line))
    }
}

struct ANESettings {
    var order: Int32 = Int32(ANE_ORDER_AUTO)
    var assumeLayout = false
    var rank4 = false               // every port wrapped to four dimensions
    var skipWhole = false           // chains only: the whole program is known to fail
    var carryState = true
    var qos: UInt32 = 0
    var compileTimeout: Double = 180
    var purgeFirst = false
}

struct ANETiming {
    var packMs = 0.0
    var evalMs = 0.0
    var unpackMs = 0.0
    var cpuMs = 0.0
}

/// A loaded program, whole (ane_runner) or in pieces (ane_chain), with one float buffer per port.
final class ANENet {
    let inputNames: [String]
    let outputNames: [String]
    let log: ANELog
    private(set) var info: ane_info? = nil
    private var runner: OpaquePointer? = nil
    private var chain: OpaquePointer? = nil
    private var inputBuffers: [UnsafeMutablePointer<Float>] = []
    private var inputCounts: [Int] = []
    private var outputBuffers: [UnsafeMutablePointer<Float>] = []
    private var outputCounts: [Int] = []
    private var inputPointers: [UnsafePointer<Float>?] = []
    private var outputPointers: [UnsafeMutablePointer<Float>?] = []
    private var error = [CChar](repeating: 0, count: 2048)

    private static func options(_ dir: UnsafeMutablePointer<CChar>, _ s: ANESettings, _ log: ANELog) -> ane_options {
        var o = ane_options()
        o.program_dir = UnsafePointer(dir)
        o.order = s.order
        o.assume_layout = s.assumeLayout ? 1 : 0
        o.rank4_ports = s.rank4 ? 1 : 0
        o.skip_whole = s.skipWhole ? 1 : 0
        o.no_state = s.carryState ? 0 : 1
        o.qos = s.qos
        o.compile_timeout_s = s.compileTimeout
        o.purge_first = s.purgeFirst ? 1 : 0
        o.log = ANELog.callback
        o.log_ctx = Unmanaged.passUnretained(log).toOpaque()     // self keeps `log` alive as long as the runner
        return o
    }

    /// Whole program.
    init(directory: URL, settings: ANESettings = ANESettings(), log: ANELog = ANELog()) throws {
        let ports = try ANEPrograms.ports(of: directory)
        inputNames = ports.inputs.map { ANENet.plain($0.0) }
        outputNames = ports.outputs.map { ANENet.plain($0) }
        self.log = log
        let dir = strdup(directory.path)!
        defer { free(dir) }
        var o = ANENet.options(dir, settings, log)
        guard let r = ane_open(&o, &error, error.count) else { throw ANEError(String(cString: error)) }
        runner = r
        info = ane_get_info(r)?.pointee
        for i in 0..<ane_num_inputs(r) {
            var p = ane_port()
            _ = ane_input_port(r, i, &p)
            add(input: Int(p.elements), isState: p.is_state != 0)
        }
        for i in 0..<ane_num_outputs(r) {
            var p = ane_port()
            _ = ane_output_port(r, i, &p)
            add(output: Int(p.elements), isState: p.is_state != 0)
        }
    }

    /// The same program in pieces around whatever the compiler refuses. The report says what that was.
    init(chained directory: URL, budget: Double, settings: ANESettings = ANESettings(), log: ANELog = ANELog()) throws {
        let ports = try ANEPrograms.ports(of: directory)
        inputNames = ports.inputs.map { $0.0 }
        outputNames = ports.outputs
        self.log = log
        let dir = strdup(directory.path)!
        defer { free(dir) }
        var o = ANENet.options(dir, settings, log)
        let work = ANEPrograms.workRoot().appendingPathComponent("chain", isDirectory: true)
        try ANEPrograms.makeDirectory(work)
        guard let c = ane_chain_open(&o, work.path, budget, &error, error.count) else { throw ANEError(String(cString: error)) }
        chain = c
        // Ports of the chain are the program's, in signature order.
        let sizes = try ANENet.sizes(of: directory)
        for (i, n) in sizes.inputs.enumerated() { add(input: n, isState: outputNames.contains("next_" + inputNames[i])) }
        for (i, n) in sizes.outputs.enumerated() { add(output: n, isState: outputNames[i].hasPrefix("next_")) }
    }

    deinit {
        ane_close(runner)
        ane_chain_close(chain)
        inputBuffers.forEach { $0.deallocate() }
        outputBuffers.forEach { $0.deallocate() }
    }

    private static func plain(_ name: String) -> String {
        return name.hasSuffix("__r4") ? String(name.dropLast(4)) : name
    }

    private static func sizes(of directory: URL) throws -> (inputs: [Int], outputs: [Int]) {
        let text = try Data(contentsOf: directory.appendingPathComponent("model.mil"))
        var err = [CChar](repeating: 0, count: 300)
        let parsed = text.withUnsafeBytes { raw in
            ac_mil_parse(raw.bindMemory(to: CChar.self).baseAddress, raw.count, &err, err.count)
        }
        guard let mil = parsed else { throw ANEError("MIL: \(String(cString: err))") }
        defer { ac_mil_free(mil) }
        func count(_ v: UnsafePointer<ac_value>) -> Int {
            var shape = v.pointee.shape
            let rank = v.pointee.rank
            return withUnsafeBytes(of: &shape) { raw in
                ac_elements(raw.bindMemory(to: Int.self).baseAddress, rank)
            }
        }
        var inputs: [Int] = []
        for i in 0..<ac_mil_num_params(mil) { inputs.append(count(ac_mil_param(mil, i)!)) }
        var outputs: [Int] = []
        for i in 0..<ac_mil_num_outputs(mil) { outputs.append(count(ac_mil_output(mil, i)!)) }
        return (inputs, outputs)
    }

    private func add(input count: Int, isState: Bool) {
        let p = UnsafeMutablePointer<Float>.allocate(capacity: count)
        p.initialize(repeating: 0, count: count)
        inputBuffers.append(p)
        inputCounts.append(count)
        inputPointers.append(isState ? nil : UnsafePointer(p))    // NULL: the runner keeps the carried state
    }

    private func add(output count: Int, isState: Bool) {
        let p = UnsafeMutablePointer<Float>.allocate(capacity: count)
        p.initialize(repeating: 0, count: count)
        outputBuffers.append(p)
        outputCounts.append(count)
        outputPointers.append(isState ? nil : p)
    }

    /// The buffer behind an input or output. State ports of a carrying program are not read or written through these.
    func input(_ name: String) -> UnsafeMutableBufferPointer<Float>? {
        guard let i = inputNames.firstIndex(of: name), i < inputBuffers.count else { return nil }
        return UnsafeMutableBufferPointer(start: inputBuffers[i], count: inputCounts[i])
    }

    func output(_ name: String) -> UnsafeMutableBufferPointer<Float>? {
        guard let i = outputNames.firstIndex(of: name), i < outputBuffers.count else { return nil }
        return UnsafeMutableBufferPointer(start: outputBuffers[i], count: outputCounts[i])
    }

    var chainReport: String {
        guard let c = chain else { return "" }
        return String(cString: ane_chain_report(c))
    }

    var isComplete: Bool { return runner != nil || (chain != nil && ane_chain_complete(chain) != 0) }

    var chainPieces: (ane: Int, cpu: Int) {
        var a: Int32 = 0, c: Int32 = 0
        if let ch = chain { _ = ane_chain_segments(ch, &a, &c) }
        return (Int(a), Int(c))
    }

    func step() throws -> ANETiming {
        var t = ane_timing()
        var cpu = 0.0
        let ok: Int32
        if let r = runner {
            ok = ane_step(r, inputPointers, outputPointers, &t, &error, error.count)
        } else {
            ok = ane_chain_step(chain, inputPointers, outputPointers, &t, &cpu, &error, error.count)
        }
        if ok == 0 { throw ANEError(String(cString: error)) }
        return ANETiming(packMs: t.pack_ms, evalMs: t.eval_ms, unpackMs: t.unpack_ms, cpuMs: cpu)
    }

    func resetState() {
        if let r = runner { ane_reset_state(r) }
        if let c = chain { ane_chain_reset_state(c) }
    }
}

/// The driving model on the direct route, used like ModelRunner.
final class ANEBackend: DrivingBackend {
    let net: ANENet
    private(set) var lastTiming = ANETiming()
    private let history = FrameHistory()
    private var outputs = [Float](repeating: 0, count: Dims.outLen)

    init(net: ANENet) throws {
        self.net = net
        for (name, count) in [("img_stack", Dims.stackLen), ("desire", 8), ("traffic_convention", 2), ("action_t", 2)] {
            guard let b = net.input(name), b.count == count else { throw ANEError("program lacks input \(name)[\(count)]") }
        }
        guard let out = net.output("outputs"), out.count == Dims.outLen else {
            throw ANEError("program lacks output outputs[\(Dims.outLen)]")
        }
        let tc = net.input("traffic_convention")!
        tc[0] = 1
        tc[1] = 0
        let at = net.input("action_t")!
        at[0] = ModelRunner.latActionT
        at[1] = ModelRunner.longActionT
    }

    convenience init(program: String) throws {
        let net = try ANENet(directory: ANEPrograms.directory(program))
        try self.init(net: net)
    }

    func resetState() {
        history.reset()
        net.resetState()
    }

    func step(desireIndex: Int?, push: (FrameHistory) -> Void) throws
        -> (outputs: [Float], ms: Double, buildMs: Double, carryMs: Double) {
        let b0 = Mono.now()
        push(history)
        history.fillStack(net.input("img_stack")!.baseAddress!)
        let desire = net.input("desire")!
        for k in 0..<8 { desire[k] = 0 }
        if let di = desireIndex, di >= 0, di < 8 { desire[di] = 1 }
        let buildMs = Mono.ms(since: b0)

        let t = try net.step()
        lastTiming = t

        let c0 = Mono.now()
        let out = net.output("outputs")!
        outputs.withUnsafeMutableBufferPointer { dst in
            dst.baseAddress!.update(from: out.baseAddress!, count: Dims.outLen)
        }
        return (outputs, t.evalMs + t.cpuMs, buildMs + t.packMs, t.unpackMs + Mono.ms(since: c0))
    }
}
